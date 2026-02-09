/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/manifold_constrained_hyper_connection_pre_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class ManifoldConstrainedHyperConnectionPreTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ManifoldConstrainedHyperConnectionPreTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ManifoldConstrainedHyperConnectionPreTilingTest TearDown" << std::endl;
    }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]);
        result += " ";
    }

    return result;
}

static void InitPlatForm(
    fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos, map<string, string>& aicoreSpec,
    map<string, string>& intrinsics, map<string, string>& socVersion)
{
    string hardwareInfo = R"({
"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
     "Intrinsic_fix_pipe_l0c2out": false,
     "Intrinsic_data_move_l12ub": true,
     "Intrinsic_data_move_l0c2ub": true,
     "Intrinsic_data_move_out2l1_nd2nz": false,
     "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
     "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
     "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    GetPlatFormInfos(hardwareInfo.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);

    platFormInfo.Init();
}

TEST_F(ManifoldConstrainedHyperConnectionPreTilingTest, test_mhc_pre_tiling_bf16_001)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::ManifoldConstrainedHyperConnectionPreCompileInfo compile_info;

    compile_info.coreNum = 24;
    compile_info.ubSize = 262144;
    std::string op_type("ManifoldConstrainedHyperConnectionPre");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    string compileInfoStr = R"({})";
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                            .Outputs({&compile_info})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    uint32_t B = 1;
    uint32_t S = 1024;
    uint32_t n = 4;
    uint32_t d = 5120;
    uint32_t phi_dim0 = n * n + 2 * n;
    uint32_t phi_dim1 = n * d;
    uint32_t bias_dim = phi_dim0;

    gert::StorageShape Shape_x = {{B, S, n, d}, {B, S, n, d}};
    gert::StorageShape Shape_phi = {{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}};
    gert::StorageShape Shape_alpha = {{3}, {3}};
    gert::StorageShape Shape_bias = {{bias_dim}, {bias_dim}};
    gert::StorageShape Shape_gamma = {{phi_dim1}, {phi_dim1}};
    gert::StorageShape Shape_hin = {{B, S, d}, {B, S, d}};
    gert::StorageShape Shape_h_post = {{B, S, n}, {B, S, n}};
    gert::StorageShape Shape_h_res = {{B, S, n, n}, {B, S, n, n}};
    gert::StorageShape Shape_inv_rms = {{B, S}, {B, S}};
    gert::StorageShape Shape_mm_res = {{B, S, phi_dim1}, {B, S, phi_dim1}};
    gert::StorageShape Shape_h_pre = {{B, S, n}, {B, S, n}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ManifoldConstrainedHyperConnectionPre")
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&Shape_x, &Shape_phi, &Shape_alpha, &Shape_bias, &Shape_gamma})
                      .OutputShapes({&Shape_hin, &Shape_h_post, &Shape_h_res, &Shape_inv_rms, &Shape_mm_res, &Shape_h_pre})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    std::cout << tiling_key << std::endl;
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
}

TEST_F(ManifoldConstrainedHyperConnectionPreTilingTest, test_mhc_pre_tiling_fp16_002)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::ManifoldConstrainedHyperConnectionPreCompileInfo compile_info;

    compile_info.coreNum = 24;
    compile_info.ubSize = 262144;
    std::string op_type("ManifoldConstrainedHyperConnectionPre");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    string compileInfoStr = R"({})";
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                            .Outputs({&compile_info})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    uint32_t B = 2;
    uint32_t S = 512;
    uint32_t n = 6;
    uint32_t d = 1024;
    uint32_t phi_dim0 = n * n + 2 * n;
    uint32_t phi_dim1 = n * d;
    uint32_t bias_dim = phi_dim0;

    gert::StorageShape Shape_x = {{B, S, n, d}, {B, S, n, d}};
    gert::StorageShape Shape_phi = {{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}};
    gert::StorageShape Shape_alpha = {{3}, {3}};
    gert::StorageShape Shape_bias = {{bias_dim}, {bias_dim}};
    gert::StorageShape Shape_gamma = {{phi_dim1}, {phi_dim1}};
    gert::StorageShape Shape_hin = {{B, S, d}, {B, S, d}};
    gert::StorageShape Shape_h_post = {{B, S, n}, {B, S, n}};
    gert::StorageShape Shape_h_res = {{B, S, n, n}, {B, S, n, n}};
    gert::StorageShape Shape_inv_rms = {{B, S}, {B, S}};
    gert::StorageShape Shape_mm_res = {{B, S, phi_dim1}, {B, S, phi_dim1}};
    gert::StorageShape Shape_h_pre = {{B, S, n}, {B, S, n}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ManifoldConstrainedHyperConnectionPre")
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&Shape_x, &Shape_phi, &Shape_alpha, &Shape_bias, &Shape_gamma})
                      .OutputShapes({&Shape_hin, &Shape_h_post, &Shape_h_res, &Shape_inv_rms, &Shape_mm_res, &Shape_h_pre})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    std::cout << tiling_key << std::endl;
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
}

TEST_F(ManifoldConstrainedHyperConnectionPreTilingTest, test_mhc_pre_tiling_failed_dtype_wrong_003)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::ManifoldConstrainedHyperConnectionPreCompileInfo compile_info;

    compile_info.coreNum = 24;
    compile_info.ubSize = 262144;
    std::string op_type("ManifoldConstrainedHyperConnectionPre");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    string compileInfoStr = R"({})";
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                            .Outputs({&compile_info})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    uint32_t B = 1;
    uint32_t S = 1024;
    uint32_t n = 4;
    uint32_t d = 5120;
    uint32_t phi_dim0 = n * n + 2 * n;
    uint32_t phi_dim1 = n * d;
    uint32_t bias_dim = phi_dim0;

    // Wrong dtype: x should be BF16/FLOAT16, but use FLOAT
    gert::StorageShape Shape_x = {{B, S, n, d}, {B, S, n, d}};
    gert::StorageShape Shape_phi = {{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}};
    gert::StorageShape Shape_alpha = {{3}, {3}};
    gert::StorageShape Shape_bias = {{bias_dim}, {bias_dim}};
    gert::StorageShape Shape_gamma = {{phi_dim1}, {phi_dim1}};
    gert::StorageShape Shape_hin = {{B, S, d}, {B, S, d}};
    gert::StorageShape Shape_h_post = {{B, S, n}, {B, S, n}};
    gert::StorageShape Shape_h_res = {{B, S, n, n}, {B, S, n, n}};
    gert::StorageShape Shape_inv_rms = {{B, S}, {B, S}};
    gert::StorageShape Shape_mm_res = {{B, S, phi_dim1}, {B, S, phi_dim1}};
    gert::StorageShape Shape_h_pre = {{B, S, n}, {B, S, n}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ManifoldConstrainedHyperConnectionPre")
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&Shape_x, &Shape_phi, &Shape_alpha, &Shape_bias, &Shape_gamma})
                      .OutputShapes({&Shape_hin, &Shape_h_post, &Shape_h_res, &Shape_inv_rms, &Shape_mm_res, &Shape_h_pre})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)  // Wrong dtype
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

TEST_F(ManifoldConstrainedHyperConnectionPreTilingTest, test_mhc_pre_tiling_failed_empty_shape_004)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::ManifoldConstrainedHyperConnectionPreCompileInfo compile_info;

    compile_info.coreNum = 24;
    compile_info.ubSize = 262144;
    std::string op_type("ManifoldConstrainedHyperConnectionPre");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);

    string compileInfoStr = R"({})";
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                            .Outputs({&compile_info})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    uint32_t B = 1;
    uint32_t S = 1024;
    uint32_t n = 4;
    uint32_t d = 0;  // Empty dimension
    uint32_t phi_dim0 = n * n + 2 * n;
    uint32_t phi_dim1 = n * d;
    uint32_t bias_dim = phi_dim0;

    gert::StorageShape Shape_x = {{B, S, n, d}, {B, S, n, d}};
    gert::StorageShape Shape_phi = {{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}};
    gert::StorageShape Shape_alpha = {{3}, {3}};
    gert::StorageShape Shape_bias = {{bias_dim}, {bias_dim}};
    gert::StorageShape Shape_gamma = {{phi_dim1}, {phi_dim1}};
    gert::StorageShape Shape_hin = {{B, S, d}, {B, S, d}};
    gert::StorageShape Shape_h_post = {{B, S, n}, {B, S, n}};
    gert::StorageShape Shape_h_res = {{B, S, n, n}, {B, S, n, n}};
    gert::StorageShape Shape_inv_rms = {{B, S}, {B, S}};
    gert::StorageShape Shape_mm_res = {{B, S, phi_dim1}, {B, S, phi_dim1}};
    gert::StorageShape Shape_h_pre = {{B, S, n}, {B, S, n}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ManifoldConstrainedHyperConnectionPre")
                      .NodeIoNum(5, 6)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&Shape_x, &Shape_phi, &Shape_alpha, &Shape_bias, &Shape_gamma})
                      .OutputShapes({&Shape_hin, &Shape_h_post, &Shape_h_res, &Shape_inv_rms, &Shape_mm_res, &Shape_h_pre})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}
