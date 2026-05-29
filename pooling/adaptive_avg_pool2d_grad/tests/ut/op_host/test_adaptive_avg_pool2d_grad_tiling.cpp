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
 * \file test_adaptive_avg_pool2d_grad_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"

using namespace std;
using namespace ge;

struct AdaptiveAvgPool2dGradCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

static const string TEST_OP_TYPE = "AdaptiveAvgPool2dGrad";

static const string COMPILE_INFO_STRING = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 40}
                                     })";

class AdaptiveAvgPool2dGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AdaptiveAvgPool2dGradTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AdaptiveAvgPool2dGradTilingTest TearDown" << std::endl; }
};

// ============ Big Kernel Tiling Tests ============

TEST_F(AdaptiveAvgPool2dGradTilingTest, big_kernel_op_registered)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, big_kernel_tiling_parse_not_null)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, big_kernel_tiling_parse_success)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaptiveAvgPool2dGradCompileInfo compile_info;
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_EQ(opImpl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, big_kernel_compile_info_correct)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaptiveAvgPool2dGradCompileInfo compile_info;
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_EQ(opImpl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    EXPECT_GT(compile_info.coreNum, 0u);
    EXPECT_GT(compile_info.ubSize, 0u);
}

// ============ Simt Kernel Tiling Tests ============

TEST_F(AdaptiveAvgPool2dGradTilingTest, simt_kernel_op_registered)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, simt_kernel_tiling_parse_not_null)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, simt_kernel_tiling_parse_success)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaptiveAvgPool2dGradCompileInfo compile_info;
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_EQ(opImpl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, simt_kernel_compile_info_correct)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AdaptiveAvgPool2dGradCompileInfo compile_info;
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_EQ(opImpl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    EXPECT_GT(compile_info.coreNum, 0u);
    EXPECT_GT(compile_info.ubSize, 0u);
}

// ============ Small Kernel Tiling Tests ============

TEST_F(AdaptiveAvgPool2dGradTilingTest, small_kernel_op_registered)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, small_kernel_tiling_parse_success)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    AdaptiveAvgPool2dGradCompileInfo compile_info;
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    ASSERT_EQ(opImpl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, small_kernel_compile_info_correct)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    AdaptiveAvgPool2dGradCompileInfo compile_info;
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    ASSERT_EQ(opImpl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    EXPECT_EQ(compile_info.coreNum, 40u);
    EXPECT_EQ(compile_info.ubSize, 196608u);
}

// ============ Shape Based Template Tiling Tests ============

static void PrepareAdaptiveAvgPool2dGradCompileInfo(AdaptiveAvgPool2dGradCompileInfo& compileInfo,
    fe::PlatFormInfos& platformInfo)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);

    platformInfo.Init();

    auto kernelHolder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()), reinterpret_cast<void*>(&platformInfo)})
            .Outputs({&compileInfo})
            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    ASSERT_EQ(opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    EXPECT_EQ(compileInfo.coreNum, 40u);
    EXPECT_EQ(compileInfo.ubSize, 196608u);
}

static void ExecuteAdaptiveAvgPool2dGradTilingKeyCase(gert::StorageShape& yGradShape,
    gert::StorageShape& xShape, gert::StorageShape& xGradShape, ge::DataType dtype, ge::Format format,
    const std::vector<int64_t>& outputSize, uint64_t expectTilingKey)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    AdaptiveAvgPool2dGradCompileInfo compileInfo;
    PrepareAdaptiveAvgPool2dGradCompileInfo(compileInfo, platformInfo);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspace, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(TEST_OP_TYPE)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, dtype, format, ge::Format::FORMAT_RESERVED)
                      .NodeInputTd(1, dtype, format, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, dtype, format, ge::Format::FORMAT_RESERVED)
                      .InputShapes({&yGradShape, &xShape})
                      .OutputShapes({&xGradShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeAttrs({{"output_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(outputSize)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);

    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(TEST_OP_TYPE.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);

    ASSERT_EQ(opImpl->tiling(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), expectTilingKey);
    EXPECT_GT(tilingContext->GetBlockDim(), 0u);
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, tiling_key_simt_kernel_nchw_fp32)
{
    gert::StorageShape yGradShape = {{1, 4, 8, 8}, {1, 4, 8, 8}};
    gert::StorageShape xShape = {{1, 4, 16, 16}, {1, 4, 16, 16}};
    gert::StorageShape xGradShape = {{1, 4, 16, 16}, {1, 4, 16, 16}};

    ExecuteAdaptiveAvgPool2dGradTilingKeyCase(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_FLOAT,
        ge::FORMAT_NCHW,
        {1, 4, 16, 16},
        GET_TPL_TILING_KEY(TPL_SIMT_KERNEL, TPL_INT32, 0));
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, tiling_key_simt_kernel_chw_fp16)
{
    gert::StorageShape yGradShape = {{4, 8, 8}, {4, 8, 8}};
    gert::StorageShape xShape = {{4, 16, 16}, {4, 16, 16}};
    gert::StorageShape xGradShape = {{4, 16, 16}, {4, 16, 16}};

    ExecuteAdaptiveAvgPool2dGradTilingKeyCase(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_FLOAT16,
        ge::FORMAT_NCL,
        {4, 16, 16},
        GET_TPL_TILING_KEY(TPL_SIMT_KERNEL, TPL_INT32, 0));
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, tiling_key_big_kernel_nchw_fp32_large_w_window)
{
    gert::StorageShape yGradShape = {{1, 128, 16, 1}, {1, 128, 16, 1}};
    gert::StorageShape xShape = {{1, 128, 16, 512}, {1, 128, 16, 512}};
    gert::StorageShape xGradShape = {{1, 128, 16, 512}, {1, 128, 16, 512}};

    ExecuteAdaptiveAvgPool2dGradTilingKeyCase(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_FLOAT,
        ge::FORMAT_NCHW,
        {1, 128, 16, 512},
        GET_TPL_TILING_KEY(TPL_BIG_KERNEL, TPL_INT32, 0));
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, tiling_key_big_kernel_nchw_fp16_large_w_window)
{
    gert::StorageShape yGradShape = {{1, 128, 16, 1}, {1, 128, 16, 1}};
    gert::StorageShape xShape = {{1, 128, 16, 1024}, {1, 128, 16, 1024}};
    gert::StorageShape xGradShape = {{1, 128, 16, 1024}, {1, 128, 16, 1024}};

    ExecuteAdaptiveAvgPool2dGradTilingKeyCase(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_FLOAT16,
        ge::FORMAT_NCHW,
        {1, 128, 16, 1024},
        GET_TPL_TILING_KEY(TPL_BIG_KERNEL, TPL_INT32, 0));
}

TEST_F(AdaptiveAvgPool2dGradTilingTest, tiling_key_big_kernel_chw_fp32_large_w_window)
{
    gert::StorageShape yGradShape = {{128, 16, 1}, {128, 16, 1}};
    gert::StorageShape xShape = {{128, 16, 512}, {128, 16, 512}};
    gert::StorageShape xGradShape = {{128, 16, 512}, {128, 16, 512}};

    ExecuteAdaptiveAvgPool2dGradTilingKeyCase(
        yGradShape,
        xShape,
        xGradShape,
        ge::DT_FLOAT,
        ge::FORMAT_NCL,
        {128, 16, 512},
        GET_TPL_TILING_KEY(TPL_BIG_KERNEL, TPL_INT32, 0));
}
