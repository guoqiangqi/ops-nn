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
#include <map>
#include <string>

#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../../op_host/op_tiling/quant_matmul_activation_quant_compile_info.h"

using namespace std;
using namespace ge;

// ============================================================================
// Test fixture: Tiling unit tests for QuantMatmulActivationQuant
// ============================================================================
class QuantMatmulActivationQuantTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "QuantMatmulActivationQuantTilingTest SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "QuantMatmulActivationQuantTilingTest TearDown" << endl;
    }

    // Helper: sets up platform info and compile info, runs tiling_parse
    static ge::graphStatus SetupTilingParse(
        const string& opType,
        const string& compileInfoStr,
        fe::PlatFormInfos& platformInfo,
        QuantMatmulActivationQuantBaseCompileInfo& compileInfo)
    {
        map<string, string> socInfos;
        map<string, string> aicoreSpec;
        map<string, string> intrinsics;
        GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
        aicoreSpec["cube_freq"] = "1800";

        platformInfo.Init();

        auto kernelHolder = gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
            .Outputs({&compileInfo})
            .Build();

        ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
        kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

        ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
        auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
        ASSERT_NE(tilingParseFunc, nullptr);
        return tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>());
    }
};

// Ascend950 compile info string
static const string kAscend950CompileInfo = R"({
    "hardware_info": {
        "BT_SIZE": 4096, "load3d_constraints": "0",
        "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
        "intrinsic_fix_pipe_l0c2out_f322bf16": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
        "Intrinsic_fix_pipe_pre_conv_cast": true,
        "Intrinsic_data_move_l12bt": true,
        "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
        "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"
    }
})";

// ---------------------------------------------------------------------------
// Case 1: basic tiling — FF, no bias, E4M3FN, gelu_tanh, OCP
// ---------------------------------------------------------------------------
TEST_F(QuantMatmulActivationQuantTilingTest, tiling_basic_ff_nobias_e4m3_gelutanh_ocp)
{
    const string opType = "QuantMatmulActivationQuant";
    const int64_t M = 128;
    const int64_t K = 512;
    const int64_t N = 256;

    // Setup shapes
    gert::StorageShape x1Shape({M, K}, {M, K});
    gert::StorageShape x2Shape;
    x2Shape.MutableOriginShape() = gert::Shape({K, N});
    x2Shape.MutableStorageShape() = gert::Shape({K / 16, N / 16, 16, 16});  // NZ
    gert::StorageShape x1ScaleShape({M, K / 32}, {M, K / 32});
    gert::StorageShape x2ScaleShape({K / 32, N}, {K / 32, N});
    gert::StorageShape yShape({M, N}, {M, N});
    gert::StorageShape yScaleShape({M, 4, 2}, {M, 4, 2});

    // Setup compile info
    fe::PlatFormInfos platformInfo;
    QuantMatmulActivationQuantBaseCompileInfo compileInfo;
    ASSERT_EQ(SetupTilingParse(opType, kAscend950CompileInfo, platformInfo, compileInfo), ge::GRAPH_SUCCESS);

    // Setup tiling context
    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType)
        .NodeIoNum(5, 2)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, &x1ScaleShape, &x2ScaleShape, nullptr})
        .OutputShapes({&yShape, &yScaleShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
        .NodeInputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"activation_type", Ops::NN::AnyValue::CreateFrom<string>("gelu_tanh")},
                    {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("mx")},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                    {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(6.0f)}})
        .TilingData(tilingData.get())
        .Workspace(workspace)
        .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// Case 2: transpose X2 + bias, E4M3FN, gelu_erf, cuBLAS
// ---------------------------------------------------------------------------
TEST_F(QuantMatmulActivationQuantTilingTest, tiling_ft_bias_e4m3_geluerf_cublas)
{
    const string opType = "QuantMatmulActivationQuant";
    const int64_t M = 64;
    const int64_t K = 256;
    const int64_t N = 512;

    gert::StorageShape x1Shape({M, K}, {M, K});
    gert::StorageShape x2Shape;
    // transposeX2=true: origin [N, K], storage NZ
    x2Shape.MutableOriginShape() = gert::Shape({N, K});
    x2Shape.MutableStorageShape() = gert::Shape({N / 16, K / 16, 16, 16});
    gert::StorageShape x1ScaleShape({M, K / 32}, {M, K / 32});
    gert::StorageShape x2ScaleShape({K / 32, N}, {K / 32, N});
    gert::StorageShape biasShape({N}, {N});
    gert::StorageShape yShape({M, N}, {M, N});
    gert::StorageShape yScaleShape({M, 8, 2}, {M, 8, 2});

    fe::PlatFormInfos platformInfo;
    QuantMatmulActivationQuantBaseCompileInfo compileInfo;
    ASSERT_EQ(SetupTilingParse(opType, kAscend950CompileInfo, platformInfo, compileInfo), ge::GRAPH_SUCCESS);

    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType)
        .NodeIoNum(5, 2)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, &x1ScaleShape, &x2ScaleShape, &biasShape})
        .OutputShapes({&yShape, &yScaleShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
        .NodeInputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                    {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"activation_type", Ops::NN::AnyValue::CreateFrom<string>("gelu_erf")},
                    {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("mx")},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                    {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                    {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(6.0f)}})
        .TilingData(tilingData.get())
        .Workspace(workspace)
        .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// Case 3: K dimension mismatch — expect tiling failure
// ---------------------------------------------------------------------------
TEST_F(QuantMatmulActivationQuantTilingTest, tiling_failed_kmismatch)
{
    const string opType = "QuantMatmulActivationQuant";
    const int64_t M = 128;
    const int64_t N = 256;

    gert::StorageShape x1Shape({M, 512}, {M, 512});   // K=512
    gert::StorageShape x2Shape;
    x2Shape.MutableOriginShape() = gert::Shape({256, N});  // K=256, mismatch
    x2Shape.MutableStorageShape() = gert::Shape({256 / 16, N / 16, 16, 16});
    gert::StorageShape x1ScaleShape({M, 512 / 32}, {M, 512 / 32});
    gert::StorageShape x2ScaleShape({256 / 32, N}, {256 / 32, N});
    gert::StorageShape yShape({M, N}, {M, N});
    gert::StorageShape yScaleShape({M, 4, 2}, {M, 4, 2});

    fe::PlatFormInfos platformInfo;
    QuantMatmulActivationQuantBaseCompileInfo compileInfo;
    ASSERT_EQ(SetupTilingParse(opType, kAscend950CompileInfo, platformInfo, compileInfo), ge::GRAPH_SUCCESS);

    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType)
        .NodeIoNum(5, 2)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, &x1ScaleShape, &x2ScaleShape, nullptr})
        .OutputShapes({&yShape, &yScaleShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
        .NodeInputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"activation_type", Ops::NN::AnyValue::CreateFrom<string>("gelu_tanh")},
                    {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("mx")},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                    {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(6.0f)}})
        .TilingData(tilingData.get())
        .Workspace(workspace)
        .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

// ---------------------------------------------------------------------------
// Case 4: unsupported dtype — expect tiling failure
// ---------------------------------------------------------------------------
TEST_F(QuantMatmulActivationQuantTilingTest, tiling_failed_invalid_dtype)
{
    const string opType = "QuantMatmulActivationQuant";
    const int64_t M = 128;
    const int64_t K = 512;
    const int64_t N = 256;

    gert::StorageShape x1Shape({M, K}, {M, K});
    gert::StorageShape x2Shape;
    x2Shape.MutableOriginShape() = gert::Shape({K, N});
    x2Shape.MutableStorageShape() = gert::Shape({K / 16, N / 16, 16, 16});
    gert::StorageShape x1ScaleShape({M, K / 32}, {M, K / 32});
    gert::StorageShape x2ScaleShape({K / 32, N}, {K / 32, N});
    gert::StorageShape yShape({M, N}, {M, N});
    gert::StorageShape yScaleShape({M, 4, 2}, {M, 4, 2});

    fe::PlatFormInfos platformInfo;
    QuantMatmulActivationQuantBaseCompileInfo compileInfo;
    ASSERT_EQ(SetupTilingParse(opType, kAscend950CompileInfo, platformInfo, compileInfo), ge::GRAPH_SUCCESS);

    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType)
        .NodeIoNum(5, 2)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, &x1ScaleShape, &x2ScaleShape, nullptr})
        .OutputShapes({&yShape, &yScaleShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        // Use FLOAT16 for x1 — op only supports FP8 types
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ)
        .NodeInputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"activation_type", Ops::NN::AnyValue::CreateFrom<string>("gelu_tanh")},
                    {"quant_mode", Ops::NN::AnyValue::CreateFrom<string>("mx")},
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                    {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(6.0f)}})
        .TilingData(tilingData.get())
        .Workspace(workspace)
        .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}
