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
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace optiling {

struct AddRmsNormMxfp8QuantCompileInfo {
    NpuArch curSocVersion = NpuArch::DAV_3510;
    int64_t totalCoreNum = 0;
    uint64_t maxUbSize = 0;
};
} // namespace optiling

class AddRmsNormMxfp8QuantTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AddRmsNormMxfp8QuantTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "AddRmsNormMxfp8QuantTiling TearDown" << std::endl;
    }
};

// Helper: compute y_scale last-dim = ceil_align(ceil(hidden_size / 32), 2)
static int64_t ComputeScaleLastDim(int64_t hiddenSize)
{
    int64_t scaleNum = (hiddenSize + 31) / 32;       // ceil(hidden_size / 32)
    int64_t scaleNumAlign = (scaleNum + 1) / 2 * 2;  // ceil_align to even
    return scaleNumAlign;
}

// ============================================================================
// Helper function to build TilingContextFaker for AddRmsNormMxfp8Quant.
// Reduces code duplication across test cases.
//
// Inputs: 3 (x1, x2, gamma)
// Outputs: 3 (y, y_scale, x)
// Attrs: epsilon (float), dst_type (int64)
// ============================================================================
static auto BuildTilingContext(
    gert::StorageShape& inputShapeX1,
    gert::StorageShape& inputShapeX2,
    gert::StorageShape& gammaShape,
    gert::StorageShape& outShapeY,
    gert::StorageShape& outShapeYScale,
    gert::StorageShape& outShapeX,
    ge::DataType inputDtype,
    ge::DataType outputYDtype,
    ge::DataType outputYScaleDtype,
    ge::DataType outputXDtype,
    float epsilon,
    int64_t dstType,
    optiling::AddRmsNormMxfp8QuantCompileInfo& compileInfo,
    fe::PlatFormInfos& platformInfo,
    std::unique_ptr<uint8_t[]>& param,
    std::unique_ptr<uint8_t[]>& workspaceSizeHolder,
    const std::string& opType)
{
    return gert::TilingContextFaker()
        .SetOpType(opType)
        .NodeIoNum(3, 3)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({&inputShapeX1, &inputShapeX2, &gammaShape})
        .OutputShapes({&outShapeY, &outShapeYScale, &outShapeX})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)   // x1
        .NodeInputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)   // x2
        .NodeInputTd(2, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)   // gamma
        .NodeOutputTd(0, outputYDtype, ge::FORMAT_ND, ge::FORMAT_ND)       // y (fp8)
        .NodeOutputTd(1, outputYScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)  // y_scale (e8m0)
        .NodeOutputTd(2, outputXDtype, ge::FORMAT_ND, ge::FORMAT_ND)       // x (residual, same as input)
        .NodeAttrs(
            {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(epsilon)},
             {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dstType)}})
        .TilingData(param.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get()))
        .Build();
}

// ============================================================================
// Test 001: Full-load + BF16 input + E4M3 output
// Small hidden_size (2560) that fits in UB -> full-load mode
// Expected TilingKey: 1000
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_fullload_bf16_e4m3)
{
    int64_t hiddenSize = 2560;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{24, 1, scaleLastDim}, {24, 1, scaleLastDim}};
    gert::StorageShape out_shape_x = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x1
            .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x2
            .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND) // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)   // y_scale
            .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Full-load + E4M3 -> TilingKey 1000
    ASSERT_EQ(tiling_key, 1000);
}

// ============================================================================
// Test 002: Full-load + FP16 input + E4M3 output
// Small hidden_size (2560) that fits in UB -> full-load mode
// Expected TilingKey: 1000
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_fullload_fp16_e4m3)
{
    int64_t hiddenSize = 2560;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{24, 1, scaleLastDim}, {24, 1, scaleLastDim}};
    gert::StorageShape out_shape_x = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)        // x1
            .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)        // x2
            .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)        // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND) // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)   // y_scale
            .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)       // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Full-load + E4M3 -> TilingKey 1000
    ASSERT_EQ(tiling_key, 1000);
}

// ============================================================================
// Test 003: Full-load + BF16 input + E5M2 output
// Small hidden_size (2560) that fits in UB -> full-load mode
// Expected TilingKey: 1001
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_fullload_bf16_e5m2)
{
    int64_t hiddenSize = 2560;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{24, 1, scaleLastDim}, {24, 1, scaleLastDim}};
    gert::StorageShape out_shape_x = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x1
            .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x2
            .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)  // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)  // y_scale
            .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)         // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E5M2))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Full-load + E5M2 -> TilingKey 1001
    ASSERT_EQ(tiling_key, 1001);
}

// ============================================================================
// Test 004: Full-load + FP16 input + E5M2 output
// Small hidden_size (2560) that fits in UB -> full-load mode
// Expected TilingKey: 1001
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_fullload_fp16_e5m2)
{
    int64_t hiddenSize = 2560;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{24, 1, scaleLastDim}, {24, 1, scaleLastDim}};
    gert::StorageShape out_shape_x = {{24, 1, hiddenSize}, {24, 1, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)       // x1
            .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)       // x2
            .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)       // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)  // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)  // y_scale
            .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)      // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E5M2))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Full-load + E5M2 -> TilingKey 1001
    ASSERT_EQ(tiling_key, 1001);
}

// ============================================================================
// Test 005: Recompute + BF16 input + E4M3 output
// Large hidden_size (10240) that exceeds UB -> recompute mode
// Expected TilingKey: 2000
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_recompute_bf16_e4m3)
{
    int64_t hiddenSize = 10240;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{170, scaleLastDim}, {170, scaleLastDim}};
    gert::StorageShape out_shape_x = {{170, hiddenSize}, {170, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x1
            .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x2
            .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND) // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)   // y_scale
            .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Recompute + E4M3 -> TilingKey 2000
    ASSERT_EQ(tiling_key, 2000);
}

// ============================================================================
// Test 006: Recompute + FP16 input + E4M3 output
// Large hidden_size (10240) that exceeds UB -> recompute mode
// Expected TilingKey: 2000
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_recompute_fp16_e4m3)
{
    int64_t hiddenSize = 10240;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{170, scaleLastDim}, {170, scaleLastDim}};
    gert::StorageShape out_shape_x = {{170, hiddenSize}, {170, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)        // x1
            .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)        // x2
            .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)        // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND) // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)   // y_scale
            .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)       // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Recompute + E4M3 -> TilingKey 2000
    ASSERT_EQ(tiling_key, 2000);
}

// ============================================================================
// Test 007: Recompute + BF16 input + E5M2 output
// Large hidden_size (10240) that exceeds UB -> recompute mode
// Expected TilingKey: 2001
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_recompute_bf16_e5m2)
{
    int64_t hiddenSize = 10240;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{170, scaleLastDim}, {170, scaleLastDim}};
    gert::StorageShape out_shape_x = {{170, hiddenSize}, {170, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x1
            .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x2
            .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)  // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)  // y_scale
            .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)         // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E5M2))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Recompute + E5M2 -> TilingKey 2001
    ASSERT_EQ(tiling_key, 2001);
}

// ============================================================================
// Test 008: Recompute + FP16 input + E5M2 output
// Large hidden_size (10240) that exceeds UB -> recompute mode
// Expected TilingKey: 2001
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_recompute_fp16_e5m2)
{
    int64_t hiddenSize = 10240;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{170, hiddenSize}, {170, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{170, scaleLastDim}, {170, scaleLastDim}};
    gert::StorageShape out_shape_x = {{170, hiddenSize}, {170, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)       // x1
            .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)       // x2
            .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)       // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND)  // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)  // y_scale
            .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)      // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E5M2))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Recompute + E5M2 -> TilingKey 2001
    ASSERT_EQ(tiling_key, 2001);
}

// ============================================================================
// Test 009: Full-load with 2D shape (batch=1, hidden_size=4096)
// Common LLM config: hidden_size 4096 (e.g., LLaMA-7B)
// Expected TilingKey: 1000
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_fullload_2d_shape)
{
    int64_t hiddenSize = 4096;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{32, hiddenSize}, {32, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{32, hiddenSize}, {32, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{32, hiddenSize}, {32, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{32, scaleLastDim}, {32, scaleLastDim}};
    gert::StorageShape out_shape_x = {{32, hiddenSize}, {32, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x1
            .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x2
            .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND) // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)   // y_scale
            .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // hidden_size=4096 with bf16 (2B each), total per-row for full-load buffers should fit in 248KB UB
    // Full-load + E4M3 -> TilingKey 1000
    ASSERT_EQ(tiling_key, 1000);
}

// ============================================================================
// Test 010: Verify y_scale shape computation
// hidden_size = 100: ceil(100/32) = 4, ceil_align(4, 2) = 4
// hidden_size = 96:  ceil(96/32) = 3, ceil_align(3, 2) = 4
// hidden_size = 64:  ceil(64/32) = 2, ceil_align(2, 2) = 2
// hidden_size = 33:  ceil(33/32) = 2, ceil_align(2, 2) = 2
// hidden_size = 32:  ceil(32/32) = 1, ceil_align(1, 2) = 2
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_y_scale_shape_computation)
{
    // Verify the helper function matches the formula: ceil_align(ceil(H/32), 2)
    EXPECT_EQ(ComputeScaleLastDim(100), 4);   // ceil(100/32)=4, align->4
    EXPECT_EQ(ComputeScaleLastDim(96), 4);    // ceil(96/32)=3, align->4
    EXPECT_EQ(ComputeScaleLastDim(64), 2);    // ceil(64/32)=2, align->2
    EXPECT_EQ(ComputeScaleLastDim(33), 2);    // ceil(33/32)=2, align->2
    EXPECT_EQ(ComputeScaleLastDim(32), 2);    // ceil(32/32)=1, align->2
    EXPECT_EQ(ComputeScaleLastDim(2560), 82); // ceil(2560/32)=80, align->80
    EXPECT_EQ(ComputeScaleLastDim(4096), 128); // ceil(4096/32)=128, align->128
    EXPECT_EQ(ComputeScaleLastDim(10240), 320); // ceil(10240/32)=320, align->320
    EXPECT_EQ(ComputeScaleLastDim(8192), 256);  // ceil(8192/32)=256, align->256
    EXPECT_EQ(ComputeScaleLastDim(1), 2);     // ceil(1/32)=1, align->2
}

// ============================================================================
// Test 011: Full-load + custom epsilon value
// Verify epsilon attribute is properly passed through tiling
// Expected TilingKey: 1000
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_custom_epsilon)
{
    int64_t hiddenSize = 2560;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{8, 1, hiddenSize}, {8, 1, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{8, 1, hiddenSize}, {8, 1, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{8, 1, hiddenSize}, {8, 1, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{8, 1, scaleLastDim}, {8, 1, scaleLastDim}};
    gert::StorageShape out_shape_x = {{8, 1, hiddenSize}, {8, 1, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    // Use a custom epsilon of 0.01 (larger than default 1e-6)
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x1
            .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x2
            .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND) // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)   // y_scale
            .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // Full-load + E4M3 -> TilingKey 1000
    ASSERT_EQ(tiling_key, 1000);
}

// ============================================================================
// Test 012: Large batch, large hidden_size (Recompute)
// shape = [365, 10116], hidden_size=10116 (not aligned to 32)
// Exercises non-aligned hidden_size handling in recompute tiling
// Expected TilingKey: 2000
// ============================================================================
TEST_F(AddRmsNormMxfp8QuantTiling, add_rms_norm_mxfp8_quant_tiling_recompute_non_aligned_hidden)
{
    int64_t hiddenSize = 10116;
    int64_t scaleLastDim = ComputeScaleLastDim(hiddenSize);

    gert::StorageShape input_shape_x1 = {{365, hiddenSize}, {365, hiddenSize}};
    gert::StorageShape input_shape_x2 = {{365, hiddenSize}, {365, hiddenSize}};
    gert::StorageShape gamma_shape = {{hiddenSize,}, {hiddenSize,}};
    gert::StorageShape out_shape_y = {{365, hiddenSize}, {365, hiddenSize}};
    gert::StorageShape out_shape_y_scale = {{365, scaleLastDim}, {365, scaleLastDim}};
    gert::StorageShape out_shape_x = {{365, hiddenSize}, {365, hiddenSize}};
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};

    string compile_info_string = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                         "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 64, "socVersion": "Ascend950"}
                })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    static optiling::AddRmsNormMxfp8QuantCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.maxUbSize = 245760;

    std::string op_type("AddRmsNormMxfp8Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(3, 3)
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&input_shape_x1, &input_shape_x2, &gamma_shape})
            .OutputShapes({&out_shape_y, &out_shape_y_scale, &out_shape_x})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x1
            .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // x2
            .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)           // gamma
            .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND) // y
            .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)   // y_scale
            .NodeOutputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)          // x (residual)
            .NodeAttrs(
                {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                 {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN))}})
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    auto tiling_key = tiling_context->GetTilingKey();
    // hidden_size=10116 is too large for UB -> Recompute + E4M3
    ASSERT_EQ(tiling_key, 2000);
}
